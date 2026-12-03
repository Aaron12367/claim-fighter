"""Feature preparation for the CMS-style claim adjudication archive dataset.

Problem: for an already-denied claim, predict whether an appeal is likely to
succeed (appeal_success_probability >= 0.5).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import load_config
from .rules import clean_category
from .utils import project_path

NUMERIC_FEATURES = [
    "claim_year",
    "secondary_dx_count",
    "documentation_completeness",
    "claim_amount_usd",
    "prior_auth_required",
    "prior_auth_obtained",
    "requires_prior_auth",
    "auth_lead_time_days",
    "historical_denial_rate",
    "avg_payment_turnaround_days",
    "timely_filing_limit_days",
]

CATEGORICAL_FEATURES = [
    "payer_type",
    "provider_specialty",
    "place_of_service_code",
    "place_of_service_desc",
    "cpt_code",
    "modifier",
    "primary_icd10_dx",
    "claim_quarter",
    "denial_category_label",
    "denial_reason_code_label",
]

NUMERIC_DEFAULTS = {
    "claim_year": 2022,
    "secondary_dx_count": 0,
    "documentation_completeness": 0.75,
    "claim_amount_usd": 500.0,
    "prior_auth_required": 0,
    "prior_auth_obtained": 0,
    "requires_prior_auth": 0,
    "auth_lead_time_days": 0,
    "historical_denial_rate": 0.10,
    "avg_payment_turnaround_days": 30,
    "timely_filing_limit_days": 180,
}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return float(default)
    except TypeError:
        pass
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    text = str(value).strip().lower()
    if text in {"true", "yes", "y"}:
        return 1.0
    if text in {"false", "no", "n"}:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def load_archive_data() -> pd.DataFrame:
    config = load_config()["archive"]
    claims = pd.read_csv(project_path(config["claims_csv"]))
    labels = pd.read_csv(project_path(config["denial_labels_csv"]))
    payer_rules = pd.read_csv(project_path(config["payer_rules_csv"]))
    split = pd.read_csv(project_path(config["split_csv"]))

    frame = claims.merge(
        labels,
        on="claim_id",
        how="inner",
        suffixes=("", "_label"),
    )
    frame = frame.merge(
        payer_rules,
        on=["payer_type", "cpt_code"],
        how="left",
        suffixes=("", "_rule"),
    )
    frame = frame.merge(split[["claim_id", "split"]], on="claim_id", how="left")

    if "denial_category_label" not in frame.columns:
        frame["denial_category_label"] = frame.get("denial_category", "unknown")
    if "denial_reason_code_label" not in frame.columns:
        frame["denial_reason_code_label"] = frame.get("denial_reason_code", "unknown")

    return frame


def load_payer_rules() -> pd.DataFrame:
    config = load_config()["archive"]
    return pd.read_csv(project_path(config["payer_rules_csv"]))


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    for column in NUMERIC_FEATURES:
        if column not in work.columns:
            work[column] = NUMERIC_DEFAULTS[column]
        work[column] = pd.to_numeric(work[column], errors="coerce").fillna(
            NUMERIC_DEFAULTS[column]
        )

    for column in CATEGORICAL_FEATURES:
        if column not in work.columns:
            work[column] = "unknown"
        work[column] = work[column].map(clean_category)

    return pd.get_dummies(
        work[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=int,
    )


def build_target(frame: pd.DataFrame) -> pd.Series:
    return (frame["appeal_success_probability"] >= 0.5).astype(int)


def numeric_defaults_from(frame: pd.DataFrame) -> dict[str, float]:
    defaults: dict[str, float] = {}
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(frame[column], errors="coerce")
        median = series.median()
        defaults[column] = (
            float(median)
            if pd.notna(median)
            else float(NUMERIC_DEFAULTS[column])
        )
    return defaults


def _lookup_payer_rule(
    claim: Mapping[str, Any],
    payer_rules: pd.DataFrame | None,
) -> dict[str, Any]:
    if payer_rules is None or payer_rules.empty:
        return {}
    payer = str(claim.get("payer_type", "")).strip()
    cpt = str(claim.get("cpt_code", "")).strip()
    match = payer_rules[
        (payer_rules["payer_type"].astype(str) == payer)
        & (payer_rules["cpt_code"].astype(str) == cpt)
    ]
    if match.empty:
        return {}
    row = match.iloc[0]
    return {
        "requires_prior_auth": row.get("requires_prior_auth", 0),
        "auth_lead_time_days": row.get("auth_lead_time_days", 0),
        "historical_denial_rate": row.get("historical_denial_rate", 0.10),
        "avg_payment_turnaround_days": row.get("avg_payment_turnaround_days", 30),
        "timely_filing_limit_days": row.get("timely_filing_limit_days", 180),
    }


def build_single_feature_frame(
    claim: Mapping[str, Any],
    feature_columns: list[str],
    numeric_defaults: Mapping[str, float] | None = None,
    payer_rules: pd.DataFrame | None = None,
) -> pd.DataFrame:
    payload = dict(claim)
    payload.setdefault("denial_category_label", payload.get("denial_category", "unknown"))
    payload.setdefault(
        "denial_reason_code_label",
        payload.get("denial_reason_code", "unknown"),
    )

    if not payload.get("claim_year"):
        submitted = pd.to_datetime(payload.get("claim_submission_date"), errors="coerce")
        payload["claim_year"] = submitted.year if pd.notna(submitted) else 2022
    if not payload.get("claim_quarter"):
        submitted = pd.to_datetime(payload.get("claim_submission_date"), errors="coerce")
        payload["claim_quarter"] = (
            f"Q{((submitted.month - 1) // 3) + 1}" if pd.notna(submitted) else "Q1"
        )

    rule_values = _lookup_payer_rule(payload, payer_rules)
    for key, value in rule_values.items():
        if key not in payload or pd.isna(payload.get(key)):
            payload[key] = value

    defaults = dict(NUMERIC_DEFAULTS)
    if numeric_defaults:
        defaults.update({key: float(value) for key, value in numeric_defaults.items()})

    row: dict[str, Any] = {}
    for column in NUMERIC_FEATURES:
        row[column] = _number(payload.get(column), defaults[column])
    for column in CATEGORICAL_FEATURES:
        row[column] = clean_category(payload.get(column, "unknown"))

    encoded = pd.get_dummies(
        pd.DataFrame([row]),
        columns=CATEGORICAL_FEATURES,
        dtype=int,
    )
    return encoded.reindex(columns=feature_columns, fill_value=0)
