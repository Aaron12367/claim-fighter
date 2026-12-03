"""Run the v2 ombudsman feature/model improvement experiment.

This script is additive. It reads ``data/ombudsman_v2/claims.csv``, writes
artifacts under ``models/ombudsman_v2/`` and never overwrites the current
default model under ``models/``.

Protocol:

- Stratified 80/20 holdout split before any preprocessing.
- Stratified 5-fold cross-validation on the training split only.
- Hyperparameter search on the training folds only.
- Final evaluation on the untouched holdout.
- Three feature sets:
  A. core facts only
  B. core facts + insurer rejection reason
  C. core facts + reason + extended legitimate policy/claim details
- Five model families:
  TF-IDF + MultinomialNB, DecisionTree, RandomForest, XGBoost, LogisticRegression.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .generate_ombudsman_v2 import overturn_probability
from .metrics import classification_metrics
from .utils import ensure_dir, load_json, now_iso, project_path, save_json

DATA_PATH = "data/ombudsman_v2/claims.csv"
OUTPUT_DIR = "models/ombudsman_v2"
BACKUP_V1_DIR = "models/backup_ombudsman_v1"
TARGET = "ombudsman_ruling"
POSITIVE_LABEL = "overturned"
NEGATIVE_LABEL = "upheld"
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
N_JOBS = 4

ALWAYS_EXCLUDED = [
    # target / outcome
    "ombudsman_ruling",
    "insurer_decision",
    "claim_description",
    # identifiers and PII
    "claim_id",
    "policy_id",
    "customer_name",
    "aadhaar_masked",
    "pincode",
    "hospital_name",
    "state",
    "city",
    # synthetic metadata
    "is_synthetic_label",
    "label_source",
    "data_version",
    "synthetic_generator",
    "label_rule_version",
    "label_flip_rate",
]

CORE_NUMERIC = [
    "age",
    "annual_income_inr",
    "bmi",
    "alcohol_units_per_week",
    "stress_level_score",
    "sum_insured",
    "policy_tenure_months",
    "past_claims_count",
    "hospital_bill_amount",
    "pre_hospitalization_expense",
    "post_hospitalization_expense",
    "non_payable_items",
    "deductible_amount",
    "co_pay_amount",
    "total_claim_amount",
    "claim_to_sum_ratio",
    "non_payable_share",
    "severity",
    "icu_days",
    "length_of_stay",
    "cashless_claim",
    "has_diabetes",
    "has_hypertension",
    "family_history_cardiac",
    "is_high_end_room",
    "pre_existing_proxy",
]

CORE_CATEGORICAL = [
    "gender",
    "marital_status",
    "occupation_type",
    "tobacco_usage",
    "physical_activity_level",
    "diet_type",
    "policy_type",
    "hospital_tier",
    "hospital_type",
    "room_category",
    "agent_channel",
]

EXTENDED_NUMERIC = [
    "waiting_period_months",
    "ped_waiting_period_months",
    "waiting_period_served",
    "ped_waiting_served",
    "waiting_period_applicable",
    "condition_disclosed",
    "room_upgrade",
    "room_upgrade_medically_necessary",
    "lower_room_available",
    "has_pre_existing_condition",
    "claim_exceeds_sum_insured",
    "documentation_completeness",
    "essential_document_missing",
    "missing_documents_count",
    "policy_rider",
]

EXTENDED_CATEGORICAL = [
    "room_rent_limit",
    "diagnosis_group",
    "diagnosis_code",
    "documentation_status",
]

FEATURE_SETS = {
    "A": {
        "label": "Facts only",
        "numeric": CORE_NUMERIC,
        "categorical": CORE_CATEGORICAL,
        "text": "A",
        "description": (
            "Core claim facts. Excludes rejection_reason, diagnosis, "
            "documentation details, waiting-period details and all outcome fields."
        ),
    },
    "B": {
        "label": "Facts + insurer rejection reason",
        "numeric": CORE_NUMERIC,
        "categorical": CORE_CATEGORICAL + ["rejection_reason"],
        "text": "B",
        "description": (
            "Experiment A plus the insurer's stated rejection reason. The reason "
            "is known before ombudsman adjudication, but the synthetic label is "
            "generated partly from it, so this may measure rule reproduction."
        ),
    },
    "C": {
        "label": "Facts + reason + extended claim/policy details",
        "numeric": CORE_NUMERIC + EXTENDED_NUMERIC,
        "categorical": CORE_CATEGORICAL
        + ["rejection_reason"]
        + EXTENDED_CATEGORICAL,
        "text": "C",
        "description": (
            "Experiment B plus legitimate pre-adjudication details: clinical "
            "diagnosis, documentation completeness, waiting-period facts, "
            "disclosure, room eligibility/necessity and rider cover. Some of "
            "these details also drive the synthetic label, so this is not "
            "evidence of real-world ombudsman accuracy."
        ),
    },
}

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _yes_no(value: Any) -> str:
    try:
        return "yes" if int(float(value)) else "no"
    except (TypeError, ValueError):
        return "no"


def _money(value: Any) -> str:
    try:
        return f"INR {float(value):,.0f}"
    except (TypeError, ValueError):
        return "INR 0"


def _text_a(row: Mapping[str, Any]) -> str:
    return (
        f"Patient aged {int(float(row['age']))} {row['gender']} with diabetes "
        f"{_yes_no(row['has_diabetes'])} and hypertension "
        f"{_yes_no(row['has_hypertension'])}, BMI {float(row['bmi']):.1f}. "
        f"Policy type {row['policy_type']}, sum insured {_money(row['sum_insured'])}, "
        f"tenure {int(float(row['policy_tenure_months']))} months, past claims "
        f"{int(float(row['past_claims_count']))}. Treated at a {row['hospital_tier']} "
        f"{row['hospital_type']} hospital in a {row['room_category']} room for "
        f"{int(float(row['length_of_stay']))} days including "
        f"{int(float(row['icu_days']))} ICU days; cashless "
        f"{_yes_no(row['cashless_claim'])}. Hospital bill "
        f"{_money(row['hospital_bill_amount'])}, non-payable items "
        f"{_money(row['non_payable_items'])} "
        f"({float(row['non_payable_share']):.2f} share), deductible "
        f"{_money(row['deductible_amount'])}, co-pay {_money(row['co_pay_amount'])}, "
        f"net claim {_money(row['total_claim_amount'])} "
        f"({float(row['claim_to_sum_ratio']):.2f} of sum insured). Severity "
        f"{float(row['severity']):.2f}; high-end room "
        f"{_yes_no(row['is_high_end_room'])}."
    )


def _text_b(row: Mapping[str, Any]) -> str:
    reason = str(row["rejection_reason"]).replace("_", " ")
    return f"{_text_a(row)} Insurer rejection reason: {reason}."


def _text_c(row: Mapping[str, Any]) -> str:
    return (
        f"{_text_b(row)} Diagnosis group {row['diagnosis_group']}, code "
        f"{row['diagnosis_code']}. Documentation {row['documentation_status']} "
        f"({float(row['documentation_completeness']):.2f}); essential document "
        f"missing {_yes_no(row['essential_document_missing'])}; missing documents "
        f"{int(float(row['missing_documents_count']))}. Applicable waiting period "
        f"{int(float(row['waiting_period_months']))} months; pre-existing waiting "
        f"period {int(float(row['ped_waiting_period_months']))} months; waiting "
        f"period applicable {_yes_no(row['waiting_period_applicable'])}; condition "
        f"disclosed {_yes_no(row['condition_disclosed'])}. Room limit "
        f"{row['room_rent_limit']}; room upgrade {_yes_no(row['room_upgrade'])}; "
        f"medically necessary {_yes_no(row['room_upgrade_medically_necessary'])}; "
        f"lower room available {_yes_no(row['lower_room_available'])}. Policy "
        f"rider covers condition {_yes_no(row['policy_rider'])}; claim exceeds "
        f"sum insured {_yes_no(row['claim_exceeds_sum_insured'])}."
    )


TEXT_BUILDERS = {"A": _text_a, "B": _text_b, "C": _text_c}


def build_text(frame: pd.DataFrame, text_set: str) -> pd.Series:
    builder = TEXT_BUILDERS[text_set]
    return frame.apply(builder, axis=1)


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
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
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
    )


def structured_pipeline(
    numeric: list[str],
    categorical: list[str],
    model: Any,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(numeric, categorical)),
            ("model", model),
        ]
    )


def model_search_spaces(
    numeric: list[str],
    categorical: list[str],
    positive_weight: float,
) -> dict[str, dict[str, Any]]:
    return {
        "decision_tree": {
            "pipeline": structured_pipeline(
                numeric,
                categorical,
                DecisionTreeClassifier(random_state=RANDOM_STATE),
            ),
            "params": {
                "model__max_depth": [4, 6, 8, 10, None],
                "model__min_samples_leaf": [5, 10, 20, 40],
                "model__criterion": ["gini", "entropy"],
                "model__class_weight": [None, "balanced"],
            },
            "n_iter": 20,
        },
        "random_forest": {
            "pipeline": structured_pipeline(
                numeric,
                categorical,
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
            "params": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [6, 10, None],
                "model__min_samples_leaf": [2, 5, 10],
                "model__max_features": ["sqrt", 0.5],
                "model__class_weight": [None, "balanced"],
            },
            "n_iter": 15,
        },
        "xgboost": {
            "pipeline": structured_pipeline(
                numeric,
                categorical,
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
            "params": {
                "model__n_estimators": [150, 250, 350],
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
                "model__reg_lambda": [1.0, 2.0],
                "model__scale_pos_weight": [1.0, positive_weight],
            },
            "n_iter": 20,
        },
        "logistic_regression": {
            "pipeline": structured_pipeline(
                numeric,
                categorical,
                LogisticRegression(
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
            "params": {
                "model__C": [0.01, 0.1, 1.0, 10.0],
                "model__class_weight": [None, "balanced"],
                "model__solver": ["liblinear", "lbfgs"],
            },
            "n_iter": 15,
        },
        "nb_text": {
            "pipeline": Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            lowercase=True,
                            strip_accents="unicode",
                        ),
                    ),
                    ("nb", MultinomialNB()),
                ]
            ),
            "params": {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2, 3],
                "tfidf__max_features": [2000, 5000, 10000],
                "tfidf__sublinear_tf": [True, False],
                "nb__alpha": [0.1, 0.3, 0.5, 1.0, 2.0],
                "nb__fit_prior": [True, False],
            },
            "n_iter": 15,
        },
    }


def _cv_summary(cv_result: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for metric in SCORING:
        key = f"test_{metric}"
        values = np.asarray(cv_result[key], dtype=float)
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
            "folds": [float(value) for value in values],
        }
    return summary


def _holdout_summary(
    estimator: Any,
    x_test: Any,
    y_test: pd.Series,
) -> dict[str, Any]:
    probability = estimator.predict_proba(x_test)[:, 1]
    metrics = classification_metrics(
        y_test.to_numpy(),
        probability,
        threshold=0.5,
    )
    return _json_safe(metrics)


def evaluate_model(
    name: str,
    search_space: Mapping[str, Any],
    x_train: Any,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> tuple[dict[str, Any], Any]:
    """Tune and evaluate a candidate on training CV only.

    The holdout set is intentionally not passed here. Holdout evaluation
    happens once per selected experiment after CV-based model selection.
    """
    started = time.time()
    search = RandomizedSearchCV(
        estimator=search_space["pipeline"],
        param_distributions=search_space["params"],
        n_iter=int(search_space["n_iter"]),
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        refit=True,
        verbose=0,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    best = search.best_estimator_
    search_seconds = time.time() - started

    cv_started = time.time()
    cv_result = cross_validate(
        best,
        x_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=N_JOBS,
        error_score="raise",
    )
    cv_seconds = time.time() - cv_started

    try:
        if "preprocess" in best.named_steps:
            feature_count = len(best.named_steps["preprocess"].get_feature_names_out())
        else:
            feature_count = len(best.named_steps["tfidf"].get_feature_names_out())
    except Exception:
        feature_count = None

    result = {
        "model": name,
        "best_params": _json_safe(search.best_params_),
        "best_cv_f1_from_search": float(search.best_score_),
        "cv": _cv_summary(cv_result),
        "feature_count": feature_count,
        "search_seconds": round(search_seconds, 2),
        "cv_seconds": round(cv_seconds, 2),
    }
    return result, best


def composite_score(metrics: Mapping[str, Any]) -> float:
    """Selection score: F1, ROC-AUC and recall, not accuracy alone."""
    roc_auc = metrics.get("roc_auc")
    roc_auc = 0.5 if roc_auc is None else float(roc_auc)
    return (
        0.50 * float(metrics["f1"])
        + 0.30 * roc_auc
        + 0.20 * float(metrics["recall"])
    )


def cv_composite(cv: Mapping[str, Any]) -> float:
    return composite_score(
        {
            "f1": cv["f1"]["mean"],
            "roc_auc": cv["roc_auc"]["mean"],
            "recall": cv["recall"]["mean"],
        }
    )


def is_eligible(
    cv: Mapping[str, Any],
    positive_rate: float,
) -> bool:
    """Reject degenerate all-positive or near-random candidates.

    An all-positive classifier has precision close to the positive rate and a
    ROC-AUC near 0.5. It can post a respectable F1 on a balanced dataset while
    carrying no ranking signal, so it must not win selection.
    """
    roc_auc = cv["roc_auc"]["mean"]
    precision = cv["precision"]["mean"]
    recall = cv["recall"]["mean"]
    if roc_auc is None or roc_auc < 0.55:
        return False
    if precision < positive_rate + 0.03:
        return False
    if recall > 0.98 and precision < positive_rate + 0.10:
        return False
    return True


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DATA_PATH)
    parser.add_argument("--out", default=OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    args = parser.parse_args(argv)

    data_path = project_path(args.csv)
    output_dir = project_path(args.out)
    ensure_dir(output_dir)

    frame = pd.read_csv(data_path)
    labels = (
        frame[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1})
    )
    valid = labels.notna()
    frame = frame.loc[valid].reset_index(drop=True)
    y = labels.loc[valid].astype(int).reset_index(drop=True)

    # Oracle diagnostic: the generator's own reversal score. This is an upper
    # bound for the synthetic rule, not a deployable model. It is never a
    # feature and is only used to explain the achievable ceiling.
    oracle_score = np.array(
        [overturn_probability(row) for _, row in frame.iterrows()],
        dtype=float,
    )
    oracle_prediction = (oracle_score >= 0.5).astype(int)
    oracle_metrics = classification_metrics(
        y.to_numpy(),
        oracle_score,
        threshold=0.5,
    )

    train_frame, test_frame, y_train, y_test = train_test_split(
        frame,
        y,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    train_frame = train_frame.reset_index(drop=True)
    test_frame = test_frame.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    # Leakage guards: no target/outcome/PII columns in any feature list.
    for spec in FEATURE_SETS.values():
        for column in spec["numeric"] + spec["categorical"]:
            if column in ALWAYS_EXCLUDED:
                raise ValueError(f"Leakage column in feature set: {column}")

    positive_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    cv = StratifiedKFold(
        n_splits=args.n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results: dict[str, Any] = {
        "generated_at": now_iso(),
        "dataset": str(data_path),
        "target": TARGET,
        "label_mapping": {NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1},
        "n_rows": int(len(frame)),
        "n_train": int(len(train_frame)),
        "n_test": int(len(test_frame)),
        "positive_rate": float(y.mean()),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "split": {
            "test_size": args.test_size,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_claim_ids": train_frame["claim_id"].tolist(),
            "test_claim_ids": test_frame["claim_id"].tolist(),
        },
        "cv": {
            "type": "StratifiedKFold",
            "n_splits": args.n_splits,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "feature_sets": {},
        "always_excluded": ALWAYS_EXCLUDED,
        "oracle_diagnostic": {
            "description": (
                "The generator's own reversal score, thresholded at 0.5. It is "
                "an upper bound for this synthetic rule, not a model and not a "
                "feature. Real ombudsman outcomes would not have this score."
            ),
            "metrics": _json_safe(oracle_metrics),
            "prediction_rate": float(oracle_prediction.mean()),
        },
        "warning": (
            "Synthetic rule-proxy labels, not verified IRDAI or ombudsman "
            "decisions. Rejection reason is available before adjudication, but "
            "the synthetic label is generated partly from it, so Experiments B "
            "and C may measure rule reproduction rather than real-world skill."
        ),
    }

    # Majority baseline (CV on training; holdout evaluated once in final phase).
    baseline_x_train = train_frame[FEATURE_SETS["A"]["numeric"] + FEATURE_SETS["A"]["categorical"]]
    baseline_x_test = test_frame[FEATURE_SETS["A"]["numeric"] + FEATURE_SETS["A"]["categorical"]]
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(baseline_x_train, y_train)
    baseline_cv = cross_validate(
        DummyClassifier(strategy="most_frequent"),
        baseline_x_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=N_JOBS,
        error_score="raise",
    )
    results["majority_baseline"] = {
        "model": "majority_class",
        "cv": _cv_summary(baseline_cv),
        "feature_count": len(FEATURE_SETS["A"]["numeric"] + FEATURE_SETS["A"]["categorical"]),
    }

    best_overall: dict[str, Any] | None = None

    for set_name, spec in FEATURE_SETS.items():
        numeric = list(dict.fromkeys(spec["numeric"]))
        categorical = list(dict.fromkeys(spec["categorical"]))
        structured_columns = numeric + categorical

        x_train = train_frame[structured_columns]
        x_test = test_frame[structured_columns]
        x_train_text = build_text(train_frame, spec["text"])
        x_test_text = build_text(test_frame, spec["text"])

        search_spaces = model_search_spaces(numeric, categorical, positive_weight)
        set_results: dict[str, Any] = {
            "label": spec["label"],
            "description": spec["description"],
            "numeric_columns": numeric,
            "categorical_columns": categorical,
            "text_columns": f"facts-only text variant {spec['text']}",
            "models": {},
        }

        for model_name, search_space in search_spaces.items():
            if model_name == "nb_text":
                model_x_train = x_train_text
            else:
                model_x_train = x_train

            print(f"[{set_name}] training {model_name} ...", flush=True)
            model_result, estimator = evaluate_model(
                model_name,
                search_space,
                model_x_train,
                y_train,
                cv,
            )
            # Selection uses cross-validation on the training split only.
            # No holdout evaluation happens in this candidate loop.
            model_result["cv_selection_score"] = cv_composite(model_result["cv"])
            model_result["eligible_for_selection"] = is_eligible(
                model_result["cv"],
                float(y_train.mean()),
            )
            set_results["models"][model_name] = model_result
            joblib.dump(estimator, output_dir / f"model_{set_name}_{model_name}.joblib")

        eligible_names = [
            name
            for name, model in set_results["models"].items()
            if model["eligible_for_selection"]
        ]
        if eligible_names:
            set_best_name = max(
                eligible_names,
                key=lambda name: set_results["models"][name]["cv_selection_score"],
            )
            selection_basis = "cross_validation"
        else:
            set_best_name = max(
                set_results["models"],
                key=lambda name: (
                    set_results["models"][name]["cv"]["roc_auc"]["mean"] or 0.0
                ),
            )
            selection_basis = "cv_roc_auc_fallback_all_degenerate"

        set_best = set_results["models"][set_best_name]
        set_results["eligible_models"] = eligible_names
        set_results["selection_basis"] = selection_basis
        set_results["best_model"] = set_best_name
        set_results["best_model_cv_metrics"] = set_best["cv"]
        results["feature_sets"][set_name] = set_results

        if (
            best_overall is None
            or set_best["cv_selection_score"] > best_overall["cv_selection_score"]
        ):
            best_overall = {
                "feature_set": set_name,
                "model": set_best_name,
                "selection_basis": selection_basis,
                "cv_selection_score": set_best["cv_selection_score"],
                "cv_metrics": set_best["cv"],
                "best_params": set_best["best_params"],
            }

    # Final holdout evaluation: exactly once per selected experiment (A, B, C).
    # No holdout metrics were computed or used during CV/tuning/selection.
    holdout_eval_counts = {"A": 0, "B": 0, "C": 0}
    holdout_predictions_written = False
    best_overall_payload: dict[str, Any] | None = None
    best_overall_estimator: Any = None

    for set_name in ("A", "B", "C"):
        spec = FEATURE_SETS[set_name]
        set_result = results["feature_sets"][set_name]
        selected_model = str(set_result["best_model"])
        estimator = joblib.load(output_dir / f"model_{set_name}_{selected_model}.joblib")

        if selected_model == "nb_text":
            x_test_selected = build_text(test_frame, spec["text"])
        else:
            x_test_selected = test_frame[spec["numeric"] + spec["categorical"]]

        # Single holdout evaluation pass for this selected experiment.
        probability = estimator.predict_proba(x_test_selected)[:, 1]
        holdout = classification_metrics(
            y_test.to_numpy(),
            probability,
            threshold=0.5,
        )
        holdout_eval_counts[set_name] += 1

        set_result["best_model_metrics"] = holdout
        set_result["accuracy_80_achieved"] = bool(holdout["accuracy"] >= 0.80)
        set_result["holdout_evaluations"] = 1
        set_result["models"][selected_model]["holdout"] = holdout

        if (
            best_overall is not None
            and set_name == best_overall["feature_set"]
            and selected_model == best_overall["model"]
        ):
            best_overall["metrics"] = holdout
            best_overall_estimator = estimator
            best_overall_payload = {
                "feature_set": set_name,
                "model": selected_model,
                "selection_basis": set_result["selection_basis"],
                "cv_selection_score": best_overall["cv_selection_score"],
                "numeric_columns": spec["numeric"],
                "categorical_columns": spec["categorical"],
                "text_variant": spec["text"] if selected_model == "nb_text" else None,
                "cv_metrics": set_result["best_model_cv_metrics"],
                "holdout_metrics": holdout,
                "best_params": set_result["models"][selected_model]["best_params"],
            }
            predictions = pd.DataFrame(
                {
                    "claim_id": test_frame["claim_id"],
                    "y_true": y_test.to_numpy(),
                    "y_probability": probability,
                    "y_pred": (probability >= 0.5).astype(int),
                }
            )
            predictions.to_csv(output_dir / "holdout_predictions.csv", index=False)
            holdout_predictions_written = True

    if not holdout_predictions_written:
        raise RuntimeError("Holdout predictions were not written during final evaluation")

    # Majority baseline holdout: one evaluation, outside candidate-model loop.
    baseline_holdout = _holdout_summary(baseline, baseline_x_test, y_test)
    results["majority_baseline"]["holdout"] = baseline_holdout
    results["majority_baseline"]["holdout_evaluations"] = 1

    results["holdout_evaluation_protocol"] = {
        "candidate_loop_holdout_evaluations": 0,
        "selected_experiment_holdout_evaluations": holdout_eval_counts,
        "total_selected_experiment_holdout_evaluations": int(sum(holdout_eval_counts.values())),
        "majority_baseline_holdout_evaluations": 1,
        "holdout_predictions_written_during_final_pass": holdout_predictions_written,
        "holdout_used_for_selection": False,
    }

    results["best_overall"] = best_overall
    joblib.dump(best_overall_estimator, output_dir / "best_model_overall.joblib")
    save_json(output_dir / "best_model_metadata.json", _json_safe(best_overall_payload))
    save_json(output_dir / "split.json", _json_safe(results["split"]))

    # Reference to the current v1 working model, kept as a backup.
    v1_reference: dict[str, Any] = {}
    for name, filename in (
        ("xgboost", "metrics_xgboost.json"),
        ("majority_baseline", "metrics_baseline.json"),
    ):
        path = project_path(BACKUP_V1_DIR, filename)
        if path.exists():
            v1_reference[name] = load_json(path)
    results["v1_reference"] = v1_reference
    results["v1_reference_note"] = (
        "The v1 reference was trained on the older 400-row dataset with a "
        "different label generator. It is not a like-for-like comparison."
    )

    v1_xgb = v1_reference.get("xgboost", {})
    best_a = results["feature_sets"]["A"]["models"][results["feature_sets"]["A"]["best_model"]]
    promotion_checks = {
        "facts_only_f1_improvement": float(best_a["holdout"]["f1"])
        - float(v1_xgb.get("f1", 0.0)),
        "facts_only_roc_auc_improvement": float(best_a["holdout"].get("roc_auc") or 0.0)
        - float(v1_xgb.get("roc_auc") or 0.0),
        "facts_only_recall_improvement": float(best_a["holdout"]["recall"])
        - float(v1_xgb.get("recall", 0.0)),
    }
    results["promotion_decision"] = {
        "default_model_changed": False,
        "reason": (
            "The v2 dataset is a new synthetic regime with a different label "
            "generator and 3,000 rows, so its metrics are not directly comparable "
            "to the 400-row v1 model. The v2 candidate is saved separately. "
            "Any 80%+ result that depends on rejection_reason is rule "
            "reproduction, not evidence of real-world ombudsman accuracy."
        ),
        "facts_only_candidate": {
            "feature_set": "A",
            "model": results["feature_sets"]["A"]["best_model"],
            "metrics": best_a["holdout"],
        },
        "v1_reference_xgboost": {
            key: v1_xgb.get(key)
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
        "checks": promotion_checks,
    }

    results = _json_safe(results)
    save_json(output_dir / "experiment_results.json", results)

    print("\n=== Summary ===")
    print(
        f"Rows: {results['n_rows']} | train: {results['n_train']} | "
        f"test: {results['n_test']} | positive rate: {results['positive_rate']:.3f}"
    )
    print(
        "Majority baseline holdout: "
        f"accuracy={results['majority_baseline']['holdout']['accuracy']:.4f} "
        f"f1={results['majority_baseline']['holdout']['f1']:.4f}"
    )
    oracle = results["oracle_diagnostic"]["metrics"]
    print(
        "Oracle rule ceiling: "
        f"accuracy={oracle['accuracy']:.4f} "
        f"roc_auc={oracle['roc_auc']:.4f} "
        f"f1={oracle['f1']:.4f}"
    )
    for set_name in ("A", "B", "C"):
        set_result = results["feature_sets"][set_name]
        best_name = set_result["best_model"]
        model = set_result["models"][best_name]
        metrics = model["holdout"]
        cv = model["cv"]
        auc = metrics.get("roc_auc")
        auc_text = "n/a" if auc is None else f"{auc:.4f}"
        print(
            f"{set_name} ({set_result['label']}): best={best_name} "
            f"[{set_result['selection_basis']}] "
            f"holdout accuracy={metrics['accuracy']:.4f} "
            f"precision={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} "
            f"roc_auc={auc_text} | "
            f"cv f1={cv['f1']['mean']:.4f}+-{cv['f1']['std']:.4f} "
            f"cv roc_auc={cv['roc_auc']['mean']:.4f}+-{cv['roc_auc']['std']:.4f}"
        )
    print(
        f"Overall best: {results['best_overall']['feature_set']} / "
        f"{results['best_overall']['model']} "
        f"(CV selection score {results['best_overall']['cv_selection_score']:.4f})"
    )
    print(f"Artifacts: {output_dir}")


if __name__ == "__main__":
    main()
