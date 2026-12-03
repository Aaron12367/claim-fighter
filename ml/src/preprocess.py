"""Cleaning, feature engineering and train/serve-consistent transforms."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import load_config
from .rules import (
    build_claim_description,
    build_neutral_claim_description,
    clean_category,
    diagnosis_for,
    is_upgrade_room,
    normalize_hospital_tier,
    normalize_reason,
    normalize_room_category,
)
from .utils import project_path

CURRENCY_COLUMNS = [
    "annual_income_inr",
    "sum_insured",
    "hospital_bill_amount",
    "pre_hospitalization_expense",
    "post_hospitalization_expense",
    "non_payable_items",
    "deductible_amount",
    "co_pay_amount",
    "total_claim_amount",
]

NUMERIC_COLUMNS = [
    "age",
    "annual_income_inr",
    "bmi",
    "alcohol_units_per_week",
    "stress_level_score",
    "sum_insured",
    "hospital_bill_amount",
    "pre_hospitalization_expense",
    "post_hospitalization_expense",
    "non_payable_items",
    "deductible_amount",
    "co_pay_amount",
    "total_claim_amount",
    "past_claims_count",
    "policy_tenure_months",
    "icu_days",
    "length_of_stay",
    "cashless_claim",
]

BOOLEAN_COLUMNS = [
    "has_diabetes",
    "has_hypertension",
    "family_history_cardiac",
]

CATEGORICAL_COLUMNS = [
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
    "rejection_reason",
    "diagnosis_code",
]

DERIVED_NUMERIC_COLUMNS = [
    "claim_to_sum_ratio",
    "non_payable_share",
    "severity",
    "room_upgrade",
    "pre_existing_proxy",
    "waiting_period_violation",
]

MODEL_INPUT_COLUMNS = (
    ["amount"]
    + NUMERIC_COLUMNS
    + DERIVED_NUMERIC_COLUMNS
    + CATEGORICAL_COLUMNS
)

# Fields that are produced by the rejection/adjudication decision, or that are
# derived from it. They must never be model inputs when the target is the
# ombudsman ruling: doing so reproduces the label rule instead of predicting it.
DECISION_DERIVED_COLUMNS = [
    "rejection_reason",
    "diagnosis_code",
    "waiting_period_violation",
]

# Facts-only feature set for the ombudsman experiment. Claim facts (tenure,
# amounts, room, severity, health flags) are allowed; the rejection reason and
# anything computed from it are not.
STRICT_MODEL_INPUT_COLUMNS = [
    column
    for column in MODEL_INPUT_COLUMNS
    if column not in DECISION_DERIVED_COLUMNS
]

PII_COLUMNS = ["customer_name", "aadhaar_masked", "pincode"]


def parse_currency(value: Any) -> float:
    """Parse '₹151,678', '151,678.00', floats and blanks into float."""
    if value is None:
        return np.nan
    try:
        if pd.isna(value):
            return np.nan
    except TypeError:
        pass
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "-"}:
        return np.nan
    cleaned = re.sub(r"[^0-9.\-]", "", text)
    if cleaned in {"", "-", "."}:
        return np.nan
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


def normalize_gender(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"f", "female", "woman"}:
        return "female"
    if text in {"m", "male", "man"}:
        return "male"
    return "unknown"


def _to_binary(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    try:
        if pd.isna(value):
            return 0
    except TypeError:
        pass
    if isinstance(value, (int, float)):
        return int(float(value) > 0)
    text = str(value or "").strip().lower()
    if text in {"1", "true", "yes", "y", "t"}:
        return 1
    try:
        return int(float(text) > 0)
    except ValueError:
        return 0


def _finite_or(value: Any, default: float) -> float:
    parsed = parse_currency(value)
    return float(parsed) if np.isfinite(parsed) else float(default)


def _months_between_series(start: pd.Series, end: pd.Series) -> pd.Series:
    months = (end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month)
    months = months - (end.dt.day < start.dt.day).astype(int)
    return months.clip(lower=0).astype(float)


def _derive_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()

    for column in CURRENCY_COLUMNS:
        df[column] = (
            df[column].map(parse_currency)
            if column in df.columns
            else np.nan
        )

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        else:
            df[column] = np.nan

    for column in BOOLEAN_COLUMNS:
        df[column] = (
            df[column].map(_to_binary)
            if column in df.columns
            else 0
        )

    for column in CATEGORICAL_COLUMNS:
        if column not in df.columns:
            df[column] = "unknown"
        else:
            df[column] = (
                df[column]
                .astype(str)
                .str.strip()
                .replace({"": "unknown", "nan": "unknown", "NaN": "unknown", "None": "unknown"})
            )

    for column in CATEGORICAL_COLUMNS:
        df[column] = df[column].map(clean_category)

    df["gender"] = df["gender"].map(normalize_gender)
    df["rejection_reason"] = df["rejection_reason"].map(normalize_reason)
    df["hospital_tier"] = df["hospital_tier"].map(normalize_hospital_tier)
    df["room_category"] = df["room_category"].map(normalize_room_category)

    start_raw = (
        df["policy_start_date"]
        if "policy_start_date" in df.columns
        else pd.Series(pd.NaT, index=df.index)
    )
    claim_raw = (
        df["claim_date"]
        if "claim_date" in df.columns
        else pd.Series(pd.NaT, index=df.index)
    )
    start = pd.to_datetime(start_raw, errors="coerce")
    claim = pd.to_datetime(claim_raw, errors="coerce")
    tenure_from_dates = _months_between_series(start, claim)

    df["policy_tenure_months"] = (
        df["policy_tenure_months"].fillna(tenure_from_dates).fillna(24)
    )

    df["diagnosis_code"] = [
        code
        if str(code).strip().lower() not in {"", "nan", "none", "unknown"}
        else diagnosis_for(reason, diabetes, hypertension)
        for code, reason, diabetes, hypertension in zip(
            df["diagnosis_code"],
            df["rejection_reason"],
            df["has_diabetes"],
            df["has_hypertension"],
        )
    ]

    df["amount"] = df["total_claim_amount"]

    sum_insured = df["sum_insured"].replace(0, np.nan)
    df["claim_to_sum_ratio"] = (df["total_claim_amount"] / sum_insured).fillna(0.0)

    bill = df["hospital_bill_amount"].replace(0, np.nan)
    df["non_payable_share"] = (df["non_payable_items"] / bill).fillna(0.0)

    df["room_upgrade"] = df["room_category"].map(
        lambda value: int(is_upgrade_room(value))
    )
    df["pre_existing_proxy"] = (
        (df["has_diabetes"] == 1)
        | (df["has_hypertension"] == 1)
        | (df["family_history_cardiac"] == 1)
    ).astype(int)
    df["severity"] = (df["icu_days"] * 2) + (df["length_of_stay"] / 5.0)
    df["waiting_period_violation"] = (
        (df["rejection_reason"] == "waiting_period")
        & (df["policy_tenure_months"] < 12)
    ).astype(int)
    df["hospital_type"] = df["hospital_tier"].map(normalize_hospital_tier)

    return df


def fit_preprocess(
    frame: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Learn imputation values from the training split only.

    ``feature_columns`` defaults to the legacy full feature set. The corrected
    ombudsman pipeline passes ``STRICT_MODEL_INPUT_COLUMNS`` so that
    decision-derived fields are never fitted or encoded.
    """
    columns = list(feature_columns or MODEL_INPUT_COLUMNS)
    work = _derive_features(frame)

    numeric_columns = [column for column in columns if column in NUMERIC_COLUMNS]
    categorical_columns = [
        column for column in columns if column in CATEGORICAL_COLUMNS
    ]

    numeric_medians: dict[str, float] = {}
    for column in numeric_columns:
        series = pd.to_numeric(work[column], errors="coerce")
        median = series.median()
        numeric_medians[column] = float(median) if pd.notna(median) else 0.0

    categorical_fill: dict[str, str] = {}
    for column in categorical_columns:
        series = (
            work[column]
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "nan": "unknown", "None": "unknown"})
        )
        mode = series.mode()
        categorical_fill[column] = str(mode.iloc[0]) if not mode.empty else "unknown"

    return {
        "numeric_medians": numeric_medians,
        "categorical_fill": categorical_fill,
        "feature_columns": columns,
    }


def transform(frame: pd.DataFrame, stats: Mapping[str, Any]) -> pd.DataFrame:
    """Apply the learned preprocessing and one-hot encoding."""
    work = _derive_features(frame)
    feature_columns = list(stats.get("feature_columns", MODEL_INPUT_COLUMNS))
    categorical_columns = [
        column for column in feature_columns if column in CATEGORICAL_COLUMNS
    ]

    for column, value in stats.get("numeric_medians", {}).items():
        if column in work.columns:
            work[column] = pd.to_numeric(work[column], errors="coerce").fillna(value)

    for column, value in stats.get("categorical_fill", {}).items():
        if column in work.columns:
            work[column] = (
                work[column]
                .astype(str)
                .str.strip()
                .replace({"": str(value), "nan": str(value), "None": str(value)})
                .fillna(str(value))
            )

    encoded = pd.get_dummies(
        work[feature_columns],
        columns=categorical_columns,
        dtype=int,
    )
    return encoded.loc[:, ~encoded.columns.duplicated()]


def align_features(frame: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return frame.reindex(columns=feature_columns, fill_value=0)


def load_raw_csv(path: str | Path | None = None) -> pd.DataFrame:
    config = load_config()
    raw_path = project_path(path or config["data"]["raw_csv"])
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw claims CSV not found at {raw_path}. "
            "Run: python3 -m src.generate_data"
        )
    return pd.read_csv(raw_path)


def save_processed_csv(frame: pd.DataFrame, path: str | Path | None = None) -> Path:
    config = load_config()
    output = project_path(path or config["data"]["processed_csv"])
    output.parent.mkdir(parents=True, exist_ok=True)
    drop_columns = [column for column in PII_COLUMNS if column in frame.columns]
    frame.drop(columns=drop_columns).to_csv(output, index=False)
    return output


def claim_to_dataframe(claim: Mapping[str, Any]) -> pd.DataFrame:
    """Convert a submitted claim JSON into the raw feature frame used in training."""
    amount = _finite_or(
        claim.get("amount", claim.get("total_claim_amount", 0)),
        0.0,
    )
    tenure = int(abs(_finite_or(claim.get("policy_tenure_months", 24), 24))) or 24

    claim_date_raw = claim.get("claim_date")
    if claim_date_raw:
        claim_date = pd.to_datetime(claim_date_raw, errors="coerce")
    else:
        claim_date = pd.Timestamp.today().normalize()
    if pd.isna(claim_date):
        claim_date = pd.Timestamp.today().normalize()

    start_raw = claim.get("policy_start_date")
    if start_raw:
        policy_start = pd.to_datetime(start_raw, errors="coerce")
        if pd.isna(policy_start):
            policy_start = claim_date - pd.DateOffset(months=tenure)
    else:
        policy_start = claim_date - pd.DateOffset(months=tenure)

    fallback_sum = amount * 2.0 if amount > 0 else 500000.0
    sum_insured = _finite_or(claim.get("sum_insured", fallback_sum), fallback_sum)
    if sum_insured <= 0:
        sum_insured = fallback_sum

    fallback_bill = amount * 1.15 if amount > 0 else 100000.0
    bill = _finite_or(claim.get("hospital_bill_amount", fallback_bill), fallback_bill)

    reason = normalize_reason(
        claim.get("rejection_reason", "insufficient_documentation")
    )
    diabetes = _to_binary(claim.get("has_diabetes", 0))
    hypertension = _to_binary(claim.get("has_hypertension", 0))
    family_history = _to_binary(claim.get("family_history_cardiac", 0))
    hospital_tier = normalize_hospital_tier(
        claim.get("hospital_tier", claim.get("hospital_type", "Tier 2"))
    )
    room_category = normalize_room_category(claim.get("room_category", "Standard"))
    icu_days = _finite_or(claim.get("icu_days", 0), 0)
    length_of_stay = _finite_or(claim.get("length_of_stay", 3), 3)

    rule_row = {
        "rejection_reason": reason,
        "policy_tenure_months": tenure,
        "age": _finite_or(claim.get("age", 45), 45),
        "total_claim_amount": amount,
        "sum_insured": sum_insured,
        "hospital_bill_amount": bill,
        "non_payable_items": _finite_or(claim.get("non_payable_items", bill * 0.08), 0),
        "room_category": room_category,
        "icu_days": icu_days,
        "length_of_stay": length_of_stay,
        "cashless_claim": _to_binary(claim.get("cashless_claim", 0)),
        "has_diabetes": diabetes,
        "has_hypertension": hypertension,
        "family_history_cardiac": family_history,
    }

    description = claim.get("claim_description") or build_claim_description(rule_row)
    diagnosis = claim.get("diagnosis_code") or diagnosis_for(
        reason, diabetes, hypertension
    )

    payload = {
        "claim_id": claim.get("claim_id", "unknown"),
        "policy_id": claim.get("policy_id", claim.get("claim_id", "unknown")),
        "gender": claim.get("gender", "unknown"),
        "age": rule_row["age"],
        "marital_status": claim.get("marital_status", "unknown"),
        "state": claim.get("state", "unknown"),
        "city": claim.get("city", "unknown"),
        "occupation_type": claim.get("occupation_type", "unknown"),
        "annual_income_inr": _finite_or(claim.get("annual_income_inr", 600000), 600000),
        "bmi": _finite_or(claim.get("bmi", 25.0), 25.0),
        "tobacco_usage": claim.get("tobacco_usage", "unknown"),
        "alcohol_units_per_week": _finite_or(
            claim.get("alcohol_units_per_week", 2), 2
        ),
        "physical_activity_level": claim.get("physical_activity_level", "unknown"),
        "diet_type": claim.get("diet_type", "unknown"),
        "has_diabetes": diabetes,
        "has_hypertension": hypertension,
        "family_history_cardiac": family_history,
        "stress_level_score": _finite_or(claim.get("stress_level_score", 5), 5),
        "policy_type": claim.get("policy_type", "individual"),
        "sum_insured": sum_insured,
        "policy_start_date": policy_start.date().isoformat(),
        "claim_date": claim_date.date().isoformat(),
        "hospital_name": claim.get("hospital_name", "unknown"),
        "hospital_tier": hospital_tier,
        "hospital_type": hospital_tier,
        "room_category": room_category,
        "icu_days": icu_days,
        "length_of_stay": length_of_stay,
        "cashless_claim": _to_binary(claim.get("cashless_claim", 0)),
        "agent_channel": claim.get("agent_channel", "direct"),
        "hospital_bill_amount": bill,
        "pre_hospitalization_expense": _finite_or(
            claim.get("pre_hospitalization_expense", bill * 0.02), 0
        ),
        "post_hospitalization_expense": _finite_or(
            claim.get("post_hospitalization_expense", bill * 0.02), 0
        ),
        "non_payable_items": rule_row["non_payable_items"],
        "deductible_amount": _finite_or(claim.get("deductible_amount", 10000), 10000),
        "co_pay_amount": _finite_or(claim.get("co_pay_amount", bill * 0.05), 0),
        "total_claim_amount": amount,
        "rejection_reason": reason,
        "insurer_decision": claim.get("insurer_decision", "rejected"),
        "claim_description": description,
        "diagnosis_code": diagnosis,
        "past_claims_count": _finite_or(claim.get("past_claims_count", 0), 0),
    }

    return pd.DataFrame([payload])


def claim_to_neutral_text(claim: Mapping[str, Any]) -> str:
    """Build the facts-only description used by the quick filter.

    The description deliberately excludes the rejection reason and the
    diagnosis code, because both are decision-derived in this dataset.
    """
    frame = _derive_features(claim_to_dataframe(claim))
    return build_neutral_claim_description(frame.iloc[0])
